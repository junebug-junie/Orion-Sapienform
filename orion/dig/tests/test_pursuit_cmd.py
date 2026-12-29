"""`dig pursue`: the words that are sent, and that nothing but "stored" is ever shown as stored."""
from __future__ import annotations

import io
import json
import subprocess
import urllib.error
from datetime import datetime, timezone

import pytest

from orion.dig import __main__ as dig
from orion.dig import pursuit as p
from orion.schemas.orion_pursuit import PursuitActRequestV1, PursuitStepRequestV1

PID, PID2 = "pursuit_0123456789ab", "pursuit_ffffffffffff"
ENV = {"ORION_TURN_CORRELATION_ID": "turn-7", "ORION_DIG_HUB_URL": "http://hub.test:8080"}
NOW = datetime(2026, 12, 26, 12, tzinfo=timezone.utc)
STORED = {"status": "stored", "pursuit_id": PID, "state": "open", "summary": "Opened it.", "act_id": "act_0123456789"}


class Hub:
    def __init__(self, *answers):
        self.answers, self.sent = list(answers), []

    def __call__(self, method, url, body, timeout):
        self.sent.append((method, url, body))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, urllib.error.HTTPError) and answer.fp:
            answer.fp.seek(0)       # one answer stands in for several calls here
        if isinstance(answer, BaseException):
            raise answer
        return answer


def http(code, detail=""):
    return urllib.error.HTTPError("http://hub.test", code, "x", {}, io.BytesIO(json.dumps({"detail": detail}).encode()))


def run(args, hub, env=ENV):
    return p.pursue(args, call=hub, environ=env, now=NOW)


def test_open_sends_the_words_and_the_turn():
    hub = Hub(STORED)
    _, lines, _ = run(["find the leak", "--about", "question", "--because", "it", "drips", "--ref", "file:/tmp/a"], hub)
    assert hub.sent == [("POST", "http://hub.test:8080/api/orion/pursuits/acts", {
        "op": "open", "turn_id": "turn-7", "words": "find the leak", "about": "question", "because": "it drips", "about_ref": "file:/tmp/a",
        "left_refs": [], "seen_in_sandbox": []})]
    PursuitActRequestV1.model_validate(hub.sent[0][2])
    assert lines[0] == "STORED: Opened it." and PID in lines[1]


def test_a_step_and_a_try():
    hub = Hub({**STORED, "step_id": "pstep_0123456789ab"})
    run(["note", "look there", "--because", "it is wet", "--kind", "next-step"], hub)
    run(["note", "turned it off", "--because", "to see", "--kind", "try", "--expected", "dry", "--result", "wet", "--ref", "act:a", "--ref", "act:b"], hub)
    first, second = (PursuitStepRequestV1.model_validate(b) for _, _, b in hub.sent)
    assert hub.sent[0][1].endswith("/api/orion/pursuits/steps") and first.kind == "next_step" and first.pursuit_id is None
    assert (second.kind, second.expected, second.result, second.refs) == ("try", "dry", "wet", ["act:a", "act:b"])


@pytest.mark.parametrize("args,sent", [
    (["--now"], {"next": "now"}),
    (["--at", "2026-12-27T09:00-07:00"], {"next": "at", "at": "2026-12-27T09:00:00-07:00"}),
    (["--wait", "juniper-chat"], {"next": "wait", "wait_ref": "juniper_chat"}),
    (["--wait", "next-touch"], {"next": "wait", "wait_ref": "next_touch"}),
    (["--wait", "record:act:act_1"], {"next": "wait", "wait_ref": "record:act:act_1"}),
    (["--finish"], {"next": "finish"}),
    (["--let-go"], {"next": "let_go"}),
])
def test_next(args, sent):
    hub = Hub(STORED)
    run(["next", *args, "--because", "why"], hub)
    body = hub.sent[0][2]
    assert {k: body[k] for k in sent} == sent and "pursuit_id" not in body and body["because"] == "why"


@pytest.mark.parametrize("args,needle", [
    (["find", "--about", "question"], "--because"),
    (["find", "--about", "person", "--because", "x"], "Never a person"),
    (["find person:p1", "--about", "thing", "--because", "x"], "a person is not the subject"),
    (["note", "x"], "--because"),
    (["note", "x", "--because", "y", "--kind", "todo"], "--kind is one of"),
    (["note", "x", "--because", "y", "--kind", "try"], "expected and what happened"),
    (["next", "--because", "x"], "one of --now"),
    (["next", "--now", "--finish", "--because", "x"], "one of --now"),
    (["next", "--now", "soon", "--because", "x"], "takes no words"),
    (["next", "--now"], "--because"),
    (["next", "--now", "--because"], "needs words"),
    (["next", "--at", "2026-12-27T09:00", "--because", "x"], "no zone"),
    (["next", "--at", "tomorrow", "--because", "x"], "--at is a time"),
    (["next", "--wait", "the mail", "--because", "x"], "exact thing"),
    (["next", "--now", "--left", "act:a", "--because", "x"], "--left says"),
    (["next", "--let-go", "it", "--because", "x"], "not the id"),
    (["next", "--let-go", PID, PID2, "--left", "act:a", "--because", "x"], "belongs to one pursuit"),
    (["pick-up", PID], "--because"),
    (["find", "--abuot", "thing"], "not taken here"),
    (["show", "it"], "not the id"),
])
def test_a_malformed_command_sends_nothing(args, needle):
    hub = Hub(STORED)
    with pytest.raises(p.PursuitError, match=needle):
        run(args, hub)
    assert not hub.sent


def test_outside_a_turn_nothing_is_sent():
    hub = Hub(STORED)
    with pytest.raises(p.PursuitError, match="only inside a turn"):
        run(["next", "--now", "--because", "x"], hub, env={})
    assert not hub.sent


@pytest.mark.parametrize("answer,word", [
    ({"status": "refused", "reason": "5 are open", "summary": "Refused"}, "REFUSED: 5 are open. Nothing was stored"),
    (http(422, "bad"), "REFUSED .*Nothing was stored"),
    (http(503, "no answer from Cortex"), "UNKNOWN: no answer from Cortex"),
    (http(500), "UNKNOWN"),
    (TimeoutError(), "UNKNOWN"),
    (urllib.error.URLError("reset"), "UNKNOWN"),
    ({"status": "stored"}, "UNKNOWN"),          # no summary: not an answer
    (["stored"], "UNKNOWN"),
])
def test_only_stored_is_shown_as_stored(answer, word):
    for args in (["find", "--about", "thing", "--because", "x"], ["note", "x", "--because", "y"], ["next", "--now", "--because", "x"]):
        hub = Hub(answer)
        with pytest.raises(p.PursuitError, match=word) as said:
            run(args, hub)
        assert "STORED" not in str(said.value) and len(hub.sent) == 1        # and it is never sent again


def test_letting_several_go_says_which_one_was_not_stored():
    hub = Hub(STORED, {"status": "refused", "reason": "it has ended", "summary": "Refused"})
    with pytest.raises(p.PursuitError) as said:
        run(["next", "--let-go", PID, PID2, "--because", "old"], hub)
    assert [b["pursuit_id"] for _, _, b in hub.sent] == [PID, PID2]
    assert "STORED" in str(said.value) and f"{PID2}: REFUSED: it has ended" in str(said.value)


def test_left_refs_are_looked_for_here(tmp_path, monkeypatch):
    def git(*a):
        return subprocess.run(["git", "-C", str(tmp_path), "-c", "user.name=o", "-c", "user.email=o@o", *a], check=True, capture_output=True, text=True).stdout.strip()

    git("init", "-q")
    (tmp_path / "made.txt").write_text("x")
    git("add", "made.txt")
    git("-c", "commit.gpgsign=false", "commit", "-q", "--no-verify", "-m", "m")
    sha = git("rev-parse", "HEAD")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path / "none"))
    monkeypatch.setenv("ORION_DIG_REPO", str(tmp_path / "none"))
    hub = Hub(STORED)
    run(["next", "--finish", "--because", "x", "--left", "file:made.txt", "--left", f"commit:{sha[:8]}", "--left", "act:act_1"], hub)
    body = hub.sent[0][2]
    here = [f"file:{tmp_path}/made.txt", f"commit:{sha}"]
    assert body["seen_in_sandbox"] == here and body["left_refs"] == [*here, "act:act_1"]
    for ref, why in ((f"file:{tmp_path}/no.txt", "not there"), ("commit:deadbeefdead", "not there"), ("page:leaks@3", "not there")):
        with pytest.raises(p.PursuitError, match=why):
            run(["next", "--finish", "--because", "x", "--left", ref], hub)
    assert len(hub.sent) == 1
    # Later the file is gone. The ending is not rewritten; the trail says what is there now.
    (tmp_path / "made.txt").unlink()
    trail = {"text": "PURSUIT x\nend", "pursuit": {"left_refs": [{"ref": r, "status": "there", "checked_by": "dig"} for r in here]}}
    _, lines, _ = run(["show", PID], Hub(trail))
    assert "made.txt (gone since)" in lines[1] and f"commit:{sha} (still there)" in lines[1]


def test_a_skill_step_sends_the_exact_version_of_the_page_and_refuses_one_that_is_not_there(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    (tmp_path / "wiki").mkdir()
    (tmp_path / "wiki" / "small-picture.v2.md").write_text("wiki:small-picture v2 turn:t written:2026-12-27T00:00:00Z kind:skill\nPictures\nsteps\n")
    hub = Hub(STORED)
    run(["note", "used it", "--because", "x", "--kind", "skill", "--ref", "page:small-picture", "--ref", "chat:c1"], hub)
    assert hub.sent[0][2]["refs"] == ["page:small-picture@2", "chat:c1"]
    with pytest.raises(p.PursuitError, match="not there"):
        run(["note", "used it", "--because", "x", "--kind", "skill", "--ref", "page:small-picture@1"], hub)
    assert len(hub.sent) == 1


def test_show_in_a_turn_is_kept_and_outside_one_is_not():
    hub = Hub({"text": "PURSUIT", "pursuit": {}})
    run(["show", PID, "--all"], hub)
    run(["show", PID], hub, env={"ORION_DIG_HUB_URL": "http://hub.test:8080"})
    assert hub.sent == [("POST", f"http://hub.test:8080/api/orion/pursuits/{PID}/read?whole=true", {"turn_id": "turn-7"}),
                        ("GET", f"http://hub.test:8080/api/pursuits/{PID}", None)]


@pytest.mark.parametrize("turns, first", [([1], "mark"), ([], "pursuit")])
def test_the_saved_file_of_a_marked_trail_begins_with_the_mark(turns, first):
    _, _, full = run(["show", PID], Hub({"pursuit": {"pursuit_id": PID}, "marked_turns": turns, "text": "PURSUIT"}))
    assert next(iter(full)) == first and (full.get("mark") == f"MARKED TRAIL {PID}") == bool(turns)


@pytest.mark.parametrize("answer", [http(503, "down"), TimeoutError(), {}, []])
def test_a_failed_look_is_not_an_empty_one(answer):
    for args in ([], ["show", PID]):
        with pytest.raises(p.PursuitError, match="does not mean there is nothing"):
            run(args, Hub(answer))


def row(pid, state, **over):
    return {"pursuit_id": pid, "words": f"words of {pid}\n# heading", "about": "thing", "why": "y", "opened_turn_id": "t", "opening_act_id": "a", "state": state,
            "turn_no": 1, "turns_in_row": 0, "opened_at": "2026-12-26T09:00:00Z", "state_at": "2026-12-23T12:00:00Z", **over}


def test_the_list_says_open_then_paused_and_starved_with_ages():
    got = {"live": [row(PID, "waiting", next_kind="wait", wait_ref="juniper_chat")], "resting": [row(PID2, "starved")], "ended": [],
           "turns_start_by_themselves": False, "marked": []}
    _, lines, _ = run([], Hub(got))
    text = "\n".join(lines)
    assert lines[0].startswith("1 of 5 open. Turns do not start by themselves now") and "opened 3 h ago" in text and "next chat" in text
    assert "0 paused, 1 starved." in text and f"{PID2}, starved for 3 days" in text
    assert f"  > words of {PID} # heading" in lines


@pytest.mark.parametrize("over,said", [
    ({"next_kind": "now", "wake_at": "2026-12-23T12:00:00Z"}, "go on now. Waiting for 3 days, due since 2026-12-23 12:00 UTC"),
    ({"next_kind": "at", "wake_at": "2026-12-26T11:00:00Z"}, "come back at 2026-12-26 11:00 UTC. Waiting for 3 days, due since 2026-12-26 11:00 UTC"),
    ({"next_kind": "at", "wake_at": "2026-12-27T11:00:00Z"}, "come back at 2026-12-27 11:00 UTC. Waiting for 3 days, not due yet"),
    ({"next_kind": "wait", "wait_ref": "juniper_chat"}, "Waiting for 3 days. Nothing checks yet whether that has come"),
    ({"next_kind": "now", "wake_at": "2026-12-23T12:00:00Z", "active_turn_id": "t2"}, "a turn is on it now"),
])
def test_a_choice_whose_time_has_passed_says_so(over, said):
    _, lines, _ = run([], Hub({"live": [row(PID, "waiting", **over)], "resting": [], "ended": [], "turns_start_by_themselves": False, "marked": []}))
    line = next(x for x in lines if x.startswith(PID))
    assert line.endswith(said) and ("due since" in line) is ("due since" in said)


@pytest.mark.parametrize("start,said", [(False, "0 paused, none can starve while turns do not start by themselves."), (True, "0 paused, 0 starved.")])
def test_a_zero_is_only_said_of_starving_when_something_could_starve(start, said):
    _, lines, _ = run([], Hub({"live": [], "resting": [], "ended": [], "turns_start_by_themselves": start, "marked": []}))
    assert said in lines and (start or "0 starved" not in "\n".join(lines))


@pytest.mark.parametrize("marked,shown", [([], True), ([PID], False), (None, False)])
def test_the_list_never_prints_words_that_may_come_from_outside(marked, shown):
    got = {"live": [row(PID, "open")], "resting": [], "ended": [], "turns_start_by_themselves": True, "marked": marked}
    if marked is None:
        del got["marked"]
    got["live"][0]["next_because"] = "PLANTED in a later turn"
    _, lines, full = run([], Hub(got))
    assert (f"words of {PID}" in "\n".join(lines)) is shown
    assert (f"words of {PID}" in json.dumps(full)) is shown and "PLANTED" not in json.dumps(full)      # the file is read with no mark either
    assert full["live"][0]["pursuit_id"] == PID


def test_the_command_line(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "turn-7")
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    hub = Hub(STORED, {"status": "refused", "reason": "it is full", "summary": "Refused"})
    monkeypatch.setattr(p, "_http", hub)
    assert dig.main(["pursue", "find the leak", "--about", "question", "--because", "it drips"]) == 0
    assert "STORED" in capsys.readouterr().out
    assert dig.main(["pursue", "next", "--now", "--because", "go"]) != 0
    seen = capsys.readouterr()
    assert "REFUSED: it is full" in seen.err and "STORED" not in seen.out
    assert dig.main(["pursue", "help"]) == 0 and "pick-up" in capsys.readouterr().out
