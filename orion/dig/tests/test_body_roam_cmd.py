"""`dig body roam`: argument checks, the turn id, what it posts, what it prints."""
from __future__ import annotations

import urllib.error

import pytest

from orion.dig import __main__ as dig
from orion.dig import body_roam as br
from orion.embodiment import body_roam_verb

ENV = {"ORION_TURN_CORRELATION_ID": "turn-7", "ORION_DIG_HUB_URL": "http://hub.test:8080/"}
START = ["start", "find", "the", "kitchen", "door", "--why", "I", "have", "not", "seen", "it"]


class Recorder:
    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.calls = answer, error, []

    def __call__(self, url, payload, timeout):
        self.calls.append((url, payload, timeout))
        if self.error is not None:
            raise self.error
        return self.answer


def test_parse_start_stop_and_intent():
    assert br.parse(START) == {"op": "start", "intent": "find the kitchen door", "why": "I have not seen it"}
    assert br.parse(["start", "look around", "--max-seconds", "120", "--why", "to see"]) == {
        "op": "start", "intent": "look around", "why": "to see", "max_seconds": 120}
    assert br.parse(["stop"]) == {"op": "stop"}
    assert br.parse(["stop", "--why", "seen", "enough"]) == {"op": "stop", "why": "seen enough"}
    assert br.parse(["intent", "go", "back"]) == {"op": "set_intent", "intent": "go back"}


@pytest.mark.parametrize("args,needle", [
    ([], "usage"),
    (["steer", "left"], "usage"),
    (["start", "look around"], "--why"),
    (["start", "--why", "x"], "intent"),
    (["start", "look", "--why"], "why"),
    (["start", "look", "--why", "x", "--max-seconds", "5"], "10 to 3600"),
    (["start", "look", "--why", "x", "--max-seconds", "soon"], "whole seconds"),
    (["start", "look", "--why", "x", "--speed", "200"], "--speed"),
    (["start", "x" * 281, "--why", "x"], "280"),
    (["stop", "now"], "usage"),
    (["stop", "--max-seconds", "30"], "--max-seconds"),
    (["intent"], "intent"),
    (["intent", "go", "--why", "x"], "--why"),
])
def test_parse_refuses_bad_words(args, needle):
    with pytest.raises(br.BodyRoamError, match=needle):
        br.parse(args)


def test_the_command_and_the_verb_agree_on_ops_limits_and_the_id_prefix():
    assert set(br.OPS.values()) == set(body_roam_verb.OPS)
    assert br.REQUEST_ID_PREFIX == body_roam_verb.REQUEST_ID_PREFIX
    assert (br.MIN_SECONDS, br.MAX_SECONDS) == (body_roam_verb.MAX_SECONDS_MIN, body_roam_verb.ROAM_MAX_SECONDS)
    assert br.TEXT_MAX_CHARS == body_roam_verb.TEXT_MAX_CHARS
    # Whatever the command posts, the verb's own argument check takes.
    for args in (START, ["stop"], ["stop", "--why", "done"], ["intent", "go back"],
                 ["start", "look", "--why", "x", "--max-seconds", "60"]):
        assert body_roam_verb.parse_args(br.parse(args))[0] is not None


def test_outside_a_turn_nothing_is_sent():
    post = Recorder({})
    with pytest.raises(br.BodyRoamError, match="only inside a turn"):
        br.roam(START, post=post, environ={"ORION_DIG_HUB_URL": "http://hub.test"})
    assert post.calls == []


def test_posts_the_turn_id_and_words_to_the_hub():
    post = Recorder({"status": "accepted", "why_code": None, "sent": True, "roam_id": "roam-77",
                     "request_id": "orion-roam-abc", "guidance": "The car took the request."})
    lines, answer = br.roam(START, post=post, environ=ENV)
    (url, payload, timeout), = post.calls
    assert url == "http://hub.test:8080/api/body/roam" and timeout == br.HTTP_TIMEOUT_SEC
    assert payload == {"turn_id": "turn-7", "op": "start", "intent": "find the kitchen door",
                       "why": "I have not seen it"}
    assert lines[0] == "body roam start: accepted"
    assert any("does not prove the car covered ground" in ln for ln in lines)
    assert "roam roam-77, request orion-roam-abc" in lines and answer["roam_id"] == "roam-77"


def test_a_refusal_prints_the_why_code_and_the_detail():
    post = Recorder({"status": "refused", "why_code": "no_window", "detail": "no roam window is open",
                     "guidance": "Juniper opens one from the Hub embodiment panel."})
    lines, _ = br.roam(["stop"], post=post, environ=ENV)
    assert lines == ["body roam stop: refused (no_window)", "no roam window is open",
                     "Juniper opens one from the Hub embodiment panel."]
    assert post.calls[0][1] == {"turn_id": "turn-7", "op": "stop"}


def test_a_lost_connection_says_unknown_and_a_4xx_says_nothing_sent():
    for error in (urllib.error.URLError("reset"), urllib.error.HTTPError("http://hub.test", 500, "boom", {}, None)):
        with pytest.raises(br.BodyRoamError, match="is unknown"):
            br.roam(START, post=Recorder(error=error), environ=ENV)
    err4 = urllib.error.HTTPError("http://hub.test", 404, "gone", {}, None)
    with pytest.raises(br.BodyRoamError, match="nothing was sent"):
        br.roam(START, post=Recorder(error=err4), environ=ENV)


def test_cli_routes_body_roam(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "turn-7")
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    post = Recorder({"status": "refused", "why_code": "not_a_window", "detail": "a session armed at the car"})
    monkeypatch.setattr(br, "_post_json", post)
    assert dig.main(["body", "roam", "start", "look around", "--why", "to see", "--max-seconds", "60"]) == 0
    out = capsys.readouterr().out
    assert "body roam start: refused (not_a_window)" in out and "full result:" in out
    assert post.calls[0][1] == {"turn_id": "turn-7", "op": "start", "intent": "look around", "why": "to see",
                                "max_seconds": 60}
    assert dig.main(["body", "roam", "intent", "go back"]) == 0
    assert post.calls[1][1] == {"turn_id": "turn-7", "op": "set_intent", "intent": "go back"}
