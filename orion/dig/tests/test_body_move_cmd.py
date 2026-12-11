"""`dig body move` (issue #4932): argument checks, the turn id, what it posts, what it prints."""
from __future__ import annotations

import json
import urllib.error

import pytest

from orion.dig import __main__ as dig
from orion.dig import body_move as bm

ENV = {"ORION_TURN_CORRELATION_ID": "turn-7", "ORION_DIG_HUB_URL": "http://hub.test:8080/"}
ARGS = ["forward", "low", "400", "--why", "to", "see", "the", "doorway"]


class Recorder:
    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.calls = answer, error, []

    def __call__(self, url, payload, timeout):
        self.calls.append((url, payload, timeout))
        if self.error is not None:
            raise self.error
        return self.answer


def test_parse_takes_four_words():
    assert bm.parse(ARGS) == {"motion": "forward", "effort": "low", "duration_ms": 400, "why": "to see the doorway"}


@pytest.mark.parametrize("args,needle", [
    (["forward", "low", "400"], "--why"),
    (["forward", "low", "400", "--why"], "--why"),
    (["sideways", "low", "400", "--why", "x"], "motion"),
    (["forward", "fast", "400", "--why", "x"], "effort"),
    (["forward", "low", "40", "--why", "x"], "200 to 1000"),
    (["forward", "low", "1.5", "--why", "x"], "whole milliseconds"),
    (["forward", "low", "--why", "x"], "usage"),
    (["forward", "low", "400", "--why", "x" * 281], "280"),
])
def test_parse_refuses_bad_words(args, needle):
    with pytest.raises(bm.BodyMoveError, match=needle):
        bm.parse(args)


def test_outside_a_turn_nothing_is_sent():
    post = Recorder({})
    with pytest.raises(bm.BodyMoveError, match="only inside a chat turn"):
        bm.move(ARGS, post=post, environ={"ORION_DIG_HUB_URL": "http://hub.test"})
    assert post.calls == []


def test_posts_the_turn_id_and_words_to_the_hub():
    post = Recorder({"status": "completed", "reason": "applied", "summary": "completed: forward low 400 ms",
                     "action_id": "orion-1", "sent": True})
    lines, answer = bm.move(ARGS, post=post, environ=ENV)
    (url, payload, timeout), = post.calls
    assert url == "http://hub.test:8080/api/body/move" and timeout == bm.HTTP_TIMEOUT_SEC
    assert payload == {"turn_id": "turn-7", "motion": "forward", "effort": "low", "duration_ms": 400,
                       "why": "to see the doorway"}
    assert lines[0] == "body move forward low 400 ms: completed (applied)"
    assert any("does not prove the wheels moved" in ln for ln in lines)
    assert any("orion-1" in ln for ln in lines)


def test_refusal_prints_reason_and_wait():
    post = Recorder({"status": "refused", "reason": "admission:too_soon", "summary": "refused: too soon",
                     "retry_after_s": 3.5})
    lines, _ = bm.move(ARGS, post=post, environ=ENV)
    assert lines[0].endswith("refused (admission:too_soon)") and "wait 3.5 s before another move" in lines


def test_a_lost_connection_says_unknown_not_refused():
    post = Recorder(error=urllib.error.URLError("reset"))
    with pytest.raises(bm.BodyMoveError, match="whether the car moved is unknown"):
        bm.move(ARGS, post=post, environ=ENV)


def test_a_hub_5xx_says_unknown_and_a_4xx_says_nothing_sent():
    err5 = urllib.error.HTTPError("http://hub.test", 500, "boom", {}, None)
    with pytest.raises(bm.BodyMoveError, match="whether the car moved is unknown"):
        bm.move(ARGS, post=Recorder(error=err5), environ=ENV)
    err4 = urllib.error.HTTPError("http://hub.test", 404, "gone", {}, None)
    with pytest.raises(bm.BodyMoveError, match="nothing was sent"):
        bm.move(ARGS, post=Recorder(error=err4), environ=ENV)


def test_default_hub_url_is_the_governor_route_to_the_host():
    assert bm.hub_url({}) == "http://host.docker.internal:8080"


def test_cli_routes_body_move(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "turn-7")
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    post = Recorder({"status": "refused", "reason": "no_session", "summary": "refused: no session armed"})
    monkeypatch.setattr(bm, "_post_json", post)
    assert dig.main(["body", "move", *ARGS]) == 0
    out = capsys.readouterr().out
    assert "refused (no_session)" in out and "full result:" in out


def test_an_unknown_outcome_is_in_the_trace_and_the_why_is_not(tmp_path):
    post = Recorder(error=urllib.error.URLError("reset"))
    with pytest.raises(bm.BodyMoveError, match="whether the car moved is unknown") as raised:
        bm.move(ARGS, post=post, environ=ENV, home=tmp_path)
    assert bm.TRACE_NOTE in str(raised.value)
    text = (tmp_path / "body" / "moves.jsonl").read_text(encoding="utf-8")
    assert "doorway" not in text and '"why"' not in text
    asked, done = (json.loads(line) for line in text.splitlines())
    assert asked["outcome"] == "asked" and asked["chooser"] == "orion" and asked["sent"] is None
    assert asked["motion"] == "forward" and asked["turn_id"] == "turn-7"
    assert done["outcome"] == "unknown" and done["reason"] == "URLError" and done["sent"] is None


def test_a_heard_answer_records_the_outcome_as_orions_ask(tmp_path):
    post = Recorder({"status": "refused", "reason": "no_session", "sent": False, "summary": "no session"})
    lines, _ = bm.move(ARGS, post=post, environ=ENV, home=tmp_path)
    assert bm.TRACE_NOTE in lines
    rows = [json.loads(line) for line in (tmp_path / "body" / "moves.jsonl").read_text().splitlines()]
    assert [row["outcome"] for row in rows] == ["asked", "refused"]
    assert rows[1]["chooser"] == "orion" and rows[1]["sent"] is False and rows[1]["reason"] == "no_session"


def test_cli_unknown_writes_the_trace_and_no_result_file(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "turn-7")
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    monkeypatch.setattr(bm, "_post_json", Recorder(error=urllib.error.URLError("reset")))
    assert dig.main(["body", "move", *ARGS]) == 1
    err = capsys.readouterr().err
    assert "unknown" in err and "moves.jsonl" in err
    assert (tmp_path / "body" / "moves.jsonl").is_file()
    assert list(tmp_path.glob("dig/**/body-move-*.json")) == []


def test_cli_bad_words_exit_1_with_usage(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    assert dig.main(["body", "move", "forward"]) == 1
    assert "usage: body move" in capsys.readouterr().err


def test_the_trace_keeps_the_hubs_why_code_and_a_null_witness(tmp_path):
    post = Recorder({"status": "refused", "reason": "origin_not_allowed", "why_code": "stopped", "sent": False,
                     "detail": "this turn was stopped; a move already sent is not recalled"})
    bm.move(ARGS, post=post, environ=ENV, home=tmp_path)
    asked, done = (json.loads(x) for x in (tmp_path / "body" / "moves.jsonl").read_text().splitlines())
    assert done["why_code"] == "stopped" and done["reason"] == "origin_not_allowed"
    assert asked["witness"] is None and done["witness"] is None  # a receipt, not a verdict (issue #4945)


def test_the_trace_drops_copied_text_that_is_not_code_shaped(tmp_path):
    post = Recorder({"status": "completed", "reason": "r" * 500, "why_code": "not a code", "sent": True,
                     "action_id": "someone-else-1"})
    bm.move(ARGS, post=post, environ=ENV, home=tmp_path)
    done = json.loads((tmp_path / "body" / "moves.jsonl").read_text().splitlines()[-1])
    assert len(done["reason"]) == bm.COPIED_MAX_CHARS and done["why_code"] is None and done["action_id"] is None
    assert done["outcome"] == "outcome_unknown" and done["action_id_dropped"] is True


def test_a_refusal_with_no_why_code_key_is_marked_absent(tmp_path):
    # Between an FCC pull and a Hub rebuild, the old Hub refusal has no why_code key.
    post = Recorder({"status": "refused", "reason": "origin_not_allowed", "sent": False})
    bm.move(ARGS, post=post, environ=ENV, home=tmp_path)
    done = json.loads((tmp_path / "body" / "moves.jsonl").read_text().splitlines()[-1])
    assert done["outcome"] == "refused" and done["why_code"] == "absent" and done["action_id"] is None


def test_a_verb_refusal_with_move_corr_is_not_marked_absent(tmp_path):
    # The verb's own refusal has no why_code. The route adds move_corr. absent would hide no_session.
    post = Recorder({"status": "refused", "reason": "no_session", "sent": False,
                     "move_corr": "941eabc1-18a7-425d-b602-525173b1f735"})
    bm.move(ARGS, post=post, environ=ENV, home=tmp_path)
    done = json.loads((tmp_path / "body" / "moves.jsonl").read_text().splitlines()[-1])
    assert done["why_code"] is None and done["reason"] == "no_session"
    text = "\n".join(bm.render_asks(*bm.read_asks(tmp_path), 10))
    assert "no_session" in text and "absent" not in text


def test_the_ask_line_keeps_the_verbs_motion_bool(tmp_path):
    post = Recorder({"status": "completed", "reason": "applied_output_ttl_elapsed", "sent": True,
                     "action_id": "orion-9", "motion_observed": False, "witness_reason": "uncalibrated"})
    lines, _ = bm.move(ARGS, post=post, environ=ENV, home=tmp_path)
    done = json.loads((tmp_path / "body" / "moves.jsonl").read_text().splitlines()[-1])
    assert done["motion_observed"] is False and done["witness_reason"] == "uncalibrated"
    assert done["witness"] is None
    assert any("camera saw no motion" in line for line in lines)
    none = Recorder({"status": "completed", "reason": "applied", "sent": True, "action_id": "orion-8"})
    lines2, _ = bm.move(ARGS, post=none, environ={**ENV, "ORION_TURN_CORRELATION_ID": "turn-8"}, home=tmp_path)
    other = json.loads((tmp_path / "body" / "moves.jsonl").read_text().splitlines()[-1])
    assert other["motion_observed"] is None and other["witness_reason"] is None
    assert any("no camera verdict" in line for line in lines2)


def test_a_completed_answer_with_no_action_id_is_not_stored_as_finished(tmp_path):
    post = Recorder({"status": "completed", "reason": "applied", "sent": True})
    bm.move(ARGS, post=post, environ=ENV, home=tmp_path)
    done = json.loads((tmp_path / "body" / "moves.jsonl").read_text().splitlines()[-1])
    assert done["outcome"] == "outcome_unknown" and done["action_id"] is None and done["action_id_dropped"] is True
    assert done["why_code"] is None  # a success body omits why_code; that is not an old Hub
    text = "\n".join(bm.render_asks(*bm.read_asks(tmp_path), 10))
    assert "id dropped" in text and "outcome_unknown" in text


def test_the_dig_prefix_matches_the_verbs():
    from orion.embodiment import body_traverse as bt
    assert bm.ACTION_ID_PREFIX == bt.ACTION_ID_PREFIX


def test_body_moves_counts_an_ask_once_and_shows_a_lone_asked_line(tmp_path):
    bm.move(ARGS, post=Recorder({"status": "completed", "reason": "applied", "sent": True, "action_id": "orion-9"}),
            environ=ENV, home=tmp_path)
    # A turn killed during the wait leaves only its asked line.
    bm.append_trace(tmp_path, {"asked_at": "2026-12-11T01:00:00+00:00", "turn_id": "turn-8", "chooser": "orion",
                               "motion": "back", "effort": "low", "duration_ms": 300, "outcome": "asked"})
    (tmp_path / "body" / "moves.jsonl").open("a").write("not json\n")
    asks, bad = bm.read_asks(tmp_path)
    assert len(asks) == 2 and bad == 1
    done = next(a for a in asks if a["turn_id"] == "turn-7")
    assert done["outcome"] == "completed" and done["sent"] is True and done["action_id"] == "orion-9"
    lone = next(a for a in asks if a["turn_id"] == "turn-8")
    assert lone["outcome"] == bm.NO_OUTCOME
    text = "\n".join(bm.render_asks(asks, bad, 10))
    assert "2 in all" in text and bm.NO_OUTCOME in text and "1 unreadable" in text and "#4945" in text


def test_cli_routes_body_moves(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    assert dig.main(["body", "moves"]) == 0
    out = capsys.readouterr().out
    assert "0 in all" in out and "no asks yet" in out and "full result:" in out
    assert dig.main(["body", "moves", "999"]) == 1
