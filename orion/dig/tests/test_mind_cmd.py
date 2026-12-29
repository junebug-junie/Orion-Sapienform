"""`dig mind-now` and `dig thread <id>` (orion/dig/mind.py, issue #5158): what is there, and "could not read" where a source fails."""

from __future__ import annotations

import csv
import io
import json
import re
import urllib.error

import pytest

from orion.dig import __main__ as dig
from orion.dig import mind
from orion.schemas.agenda import AgendaWorkV1
from orion.prime.tests.agenda_world import DOCK, T0, WORDS, busy, long_one, upstream

PRESENCE = {"presence": "present", "activation": "low_activity", "reason": "thought_ended", "cause_ref": None, "body": "idle",
            "since": "2026-12-16T20:33:06Z", "as_of": "2026-12-16T22:52:59Z", "unread": []}
AGENDA = busy()
THREAD = AGENDA.threads[0].thread_id


def table(rows):
    out = io.StringIO()
    if rows:
        w = csv.DictWriter(out, list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return out.getvalue()


class Psql:
    """Answers each query by the table it names; ``fail`` names the ones that do not answer."""

    role = "orion_readonly"

    def __init__(self, *fail, stored=(), unlooked=()):
        self.fail, self.stored, self.unlooked, self.asked = fail, list(stored), list(unlooked), []

    def run(self, sql, flags):
        self.asked.append(sql)
        source = next(t for t in ("prime_agenda_item", "orion_scope.exploration_work", "orion_scope.scout_look", "exploration_finding", "temporal_self_event")
                      if f"FROM {t}" in sql)
        if source in self.fail:
            return f'psql:<stdin>:2: ERROR:  permission denied for table {source.split(".")[-1]}', 3
        if source == "orion_scope.exploration_work" and "GROUP BY" in sql:
            return table([{"kind": "explorer", "state": "done", "n": 12, "last": "2026-12-16T22:00:00Z"}]), 0
        if source == "orion_scope.exploration_work" and "untested_on_purpose" in sql:
            return table(self.unlooked), 0
        if source == "orion_scope.exploration_work":
            return table([{"kind": "explorer", "domain": "memory", "start_ref": DOCK, "state": "running", "waiting_on": ""}]), 0
        if source == "orion_scope.scout_look":
            return table([{"status": "inconclusive", "n": 9, "regions": 9, "last": "2026-12-16T21:00:00Z"}]), 0
        if source == "exploration_finding":
            return table([{"finding_id": f"f{n}", "kind": "connection", "things": "[]", "evidence_refs": json.dumps([f"rec:f{n}", DOCK]), "upstream": "u",
                           "measure": 1, "found_at": T0} for n in (1, 2, 3)]), 0
        if source == "prime_agenda_item":
            return table(self.stored), 0
        return table([{"ref": k, "words": v} for k, v in WORDS.items()]), 0


def get(path):
    return {"/presence": PRESENCE, "/agenda": upstream(AGENDA)}[path]


def refused(code, detail):
    def ask(path):
        raise urllib.error.HTTPError("u", code, "no", {}, io.BytesIO(json.dumps({"detail": detail}).encode()))
    return ask


@pytest.fixture
def out(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    return dig.Out("t")


def test_mind_now_prints_every_part(out):
    psql = Psql()
    text = dig.cmd_mind_now(out, psql, get)
    assert "COULD NOT READ" not in text
    assert "Prime: present, low_activity, since 2026-12-16 20:33Z (thought_ended)." in text
    assert "Explorers, looks asked for in the last 24 h or still open: 12 done." in text and "now running: memory, from referent 11111111" in text
    assert "Sentinels, looks in the last 24 h: 9 inconclusive." in text
    assert "Agenda: 2 open thread(s), 1 ready. Findings started 3 of at most 8 thoughts in 24 h." in text
    assert f"thread {THREAD}: Ready: findings from 2 separate sources point at it." in text
    assert "“the dock”" in text and "7 open findings" in text and "refused, nothing can be opened from there" in text
    assert json.loads(open(text.rsplit(": ", 1)[1], encoding="utf-8").read())["agenda"]["threads"][0]["findings"]


def test_a_start_left_unlooked_on_purpose_is_said_with_its_reason(out):
    """Issue #6025: a written-off start is a row in the ledger, and this is where Orion meets it later."""
    row = {"start_ref": "referent:lake", "reason": "untested_on_purpose: 3 looks did not open it (#6025)", "n": 7, "at": "2026-12-30T09:00:00Z"}
    text = dig.cmd_mind_now(out, Psql(unlooked=[row]), get)
    assert "Left unlooked on purpose, since the beginning: 7. The newest:" in text
    assert "2026-12-30 09:00Z" in text and "[referent:lake]: 3 looks did not open it (#6025)" in text
    assert "Left unlooked" not in dig.cmd_mind_now(out, Psql(), get)


def test_how_a_look_was_picked_is_never_asked_for(out):
    """The modes and picks are being compared: neither the command nor its file may carry them."""
    psql = Psql()
    dig.cmd_mind_now(out, psql, get)
    dig.cmd_thread(THREAD, out, psql, get)
    asked = " ".join(psql.asked)
    for column in ("mode", "why", "asked_by", "picked_by", "reach", "*,", "SELECT *"):
        assert column not in asked


@pytest.mark.parametrize("fail, said, still", [
    ("orion_scope.exploration_work", "COULD NOT READ the explorers' looks: needs GRANT SELECT", "Sentinels, looks"),
    ("orion_scope.scout_look", "COULD NOT READ the sentinels' looks: needs GRANT SELECT", "Explorers, looks"),
    ("temporal_self_event", "COULD NOT READ the names of the records", "Agenda: 2 open thread(s)")])
def test_a_part_that_fails_says_so_and_the_rest_is_there(out, fail, said, still):
    text = dig.cmd_mind_now(out, Psql(fail), get)
    assert text.startswith(said) and still in text


@pytest.mark.parametrize("ask, why", [
    (refused(404, "Not Found"), "this version of orion-mind has no agenda yet"),
    (refused(503, "agenda_unread: the saved agenda does not parse"), "agenda_unread: the saved agenda does not parse"),
    (lambda path: {"agenda": {}}, "an agenda dig does not understand"),
    (lambda path: {**upstream(AGENDA), "agenda": {"epoch": "x"}}, "an agenda dig does not understand")])
def test_an_agenda_that_cannot_be_read_is_never_an_empty_one(out, ask, why):
    text = dig.cmd_mind_now(out, Psql(), ask)
    assert "COULD NOT READ the agenda: " in text and why in text and "open thread(s)" not in text


def test_a_body_that_holds_a_ready_thread_is_said(out):
    held = lambda path: PRESENCE if path == "/presence" else upstream(AGENDA, wake_held_by="body_strained")  # noqa: E731
    assert "A ready thread starts no thought at the moment: Prime's body is strained." in dig.cmd_mind_now(out, Psql(), held)


def test_findings_that_stopped_coming_in_are_said(out):
    old = lambda path: PRESENCE if path == "/presence" else upstream(AGENDA, findings_error="orion-explorer did not answer")  # noqa: E731
    assert "COULD NOT READ the newest findings (orion-explorer did not answer); last read 2026-12-16 17:00Z" in dig.cmd_mind_now(out, Psql(), old)


def test_regions_that_could_not_be_read_are_said(out):
    half = lambda path: PRESENCE if path == "/presence" else upstream(AGENDA, regions_read=False)  # noqa: E731
    assert "COULD NOT READ whether the changes the sentinels found are still there" in dig.cmd_mind_now(out, Psql(), half)


def test_switched_off_is_not_unread_and_not_empty(out):
    off = refused(404, "the agenda is off (PRIME_EXPLORER_URL is empty)")
    text = dig.cmd_mind_now(out, Psql(), lambda path: PRESENCE if path == "/presence" else off(path))
    assert "Agenda: switched off." in text and "COULD NOT READ" not in text and "open thread(s)" not in text


def test_the_states_asked_for_are_the_ones_the_explorer_stores():
    from typing import get_args

    from orion.schemas.exploration import ExplorationWorkV1
    states = set(get_args(ExplorationWorkV1.model_fields["state"].annotation))
    for sql in (mind.WORK_SQL, mind.NOW_SQL):
        asked = set(re.findall(r"'(\w+)'", sql.split("state IN (")[1].split(")")[0]))
        assert asked == states - {"done", "refused", "failed", "stopped"}


def test_a_full_agenda_still_says_what_was_dropped_and_refused(out):
    """The threads come last and are capped, so the page never loses the lines about the agenda itself."""
    long = long_one().model_copy(update={"dropped": {"open_items": 3}, "refused": AGENDA.refused, "looks": AGENDA.looks})
    text = dig.cmd_mind_now(out, Psql(), lambda path: PRESENCE if path == "/presence" else upstream(long))
    assert "41 open thread(s), 1 ready" in text and "Dropped because the agenda was full: 3 open findings." in text and "answer(s) were refused" in text
    assert "and 33 more threads in the file." in text and "the rest is in the file)" not in text


def test_work_prime_asked_for_is_shown_only_when_there_is_any(out):
    assert "Prime asked for: Are the two" not in dig.cmd_mind_now(out, Psql(), get)
    asked = {"ask": "investigate", "thread_id": THREAD, "question": "Are the two one thing?", "finding_ids": ["f1"], "thought_id": "th1", "asked_at": T0}
    work = [AgendaWorkV1(request_id="w1", state="done", outcome="not_connected", words="They share nothing.", ended_at=T0, **asked),
            AgendaWorkV1(request_id="w2", state="refused", reason="four were started today", **asked)]
    text = dig.cmd_mind_now(out, Psql(), lambda path: PRESENCE if path == "/presence" else upstream(AGENDA.model_copy(update={"work": work})))
    assert re.search(r"investigation Prime asked for: Are the two one thing\?: .+: They share nothing\.", text)
    assert re.search(r"investigation Prime asked for: Are the two one thing\?: .+, four were started today", text)


def test_names_over_the_limit_are_said(out, monkeypatch):
    monkeypatch.setattr(mind.av, "WORDS_REFS_MAX", 2)
    assert "too many for one read" in dig.cmd_mind_now(out, Psql(), get)


def test_nothing_readable_is_an_error_and_not_a_page(out):
    def down(path):
        raise OSError("no route")
    with pytest.raises(dig.DigError, match="nothing could be read"):
        dig.cmd_mind_now(out, Psql("orion_scope.exploration_work", "orion_scope.scout_look"), down)


def test_a_thread_shows_evidence_shared_sources_and_answers(out):
    text = dig.cmd_thread(f"thread:{THREAD}", out, Psql(), get)
    assert "About: “the dock”, “The car did not charge on Saturday night”. 2 separate source(s)." in text
    assert text.count("shared with 1 other(s) here, so they count once") == 2
    assert "does not count: it comes from a look Prime asked for" in text
    assert "evidence: rec:f1" in text and f"evidence: {DOCK} “the dock”" in text
    assert text.count("the finding's own record is not there") == 1      # f4
    assert "refused: Prime, join it with another thread: the thread to join it with is not open" in text
    answered = dig.cmd_thread(AGENDA.threads[1].thread_id, out, Psql(), get)
    assert 'Prime said: keep it, because "the runs stopped after the update" (2026-12-16 13:00Z)' in answered


def test_a_guess_that_went_wrong_names_its_result_and_is_not_called_missing():
    assert mind._evidence_lines({}, "miss-exp_1", {}) == ["    evidence: expectation_result:exp_1"]


def test_evidence_that_cannot_be_read_is_not_missing_evidence(out):
    text = dig.cmd_thread(THREAD, out, Psql("exploration_finding"), get)
    assert text.startswith("COULD NOT READ the evidence: needs GRANT SELECT ON exploration_finding") and "not there" not in text


STORED = [{"finding_id": "f1", "label": f"{DOCK} has been silent", "state": "answered", "outcome": "set_aside", "reason": "", "opened_at": "2026-12-01 10:00:00+00",
           "closed_at": "2026-12-01 11:00:00+00", "direction": json.dumps({"by": "juniper", "action": "set_aside", "reason": "old news"}), "prime_answer": ""}]


def test_a_thread_that_left_the_live_agenda_is_read_from_the_stored_items(out):
    text = dig.cmd_thread("gone-1", out, Psql(stored=STORED), get)
    assert "from the stored items: it is no longer on the live agenda" in text and "Which findings shared a source is not stored." in text
    assert "“the dock” has been silent" in text and 'set aside 2026-12-01 11:00Z; Juniper said: set it aside, because "old news"' in text
    assert "closed before any answer" not in text


def test_a_stored_item_says_that_nobody_answered_before_its_work_closed(out):
    late = {**STORED[0], "prime_answer": "none_before_close"}
    nobody = {**late, "outcome": "expired", "direction": ""}
    assert 'because "old news"; its work had closed before any answer' in dig.cmd_thread("gone-1", out, Psql(stored=[late]), get)
    assert "no answer; its work had closed before any answer" in dig.cmd_thread("gone-1", out, Psql(stored=[nobody]), get)


def test_no_such_thread_is_said_only_when_both_places_were_read(out):
    with pytest.raises(dig.DigError, match="no thread gone-1: not on the live agenda, and no stored item has it"):
        dig.cmd_thread("gone-1", out, Psql(), get)
    with pytest.raises(dig.DigError, match="It may be there"):
        dig.cmd_thread("gone-1", out, Psql(), refused(503, "agenda_unread"))
    with pytest.raises(dig.DigError, match="needs GRANT SELECT ON prime_agenda_item TO orion_readonly.*does not say that there is no such thread"):
        dig.cmd_thread("gone-1", out, Psql("prime_agenda_item"), get)
    psql = Psql()
    with pytest.raises(dig.DigError, match="not a thread id"):
        dig.cmd_thread("x' OR 1=1", out, psql, get)
    assert psql.asked == []


def test_the_address_is_the_one_of_the_container_network(monkeypatch):
    monkeypatch.delenv("ORION_DIG_MIND_URL", raising=False)
    assert mind.mind_url() == "http://orion-athena-mind:6611"
    monkeypatch.setenv("ORION_DIG_MIND_URL", "http://m:1/")
    assert mind.mind_url() == "http://m:1"


def test_the_commands_are_wired(monkeypatch, capsys, tmp_path):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setattr(dig, "cmd_mind_now", lambda out: "NOW")
    monkeypatch.setattr(dig, "cmd_thread", lambda tid, out: f"ONE {tid}")
    assert dig.main(["mind-now"]) == 0 and dig.main(["thread", "t1"]) == 0
    assert capsys.readouterr().out == "NOW\nONE t1\n"
    assert "mind-now" in dig.HELP and "thread <id>" in dig.HELP
