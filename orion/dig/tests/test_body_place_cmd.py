"""`dig body places` and `dig body place`: the list, the argument checks, what is posted, what is printed."""
from __future__ import annotations

import urllib.error

import pytest

from orion.dig import __main__ as dig
from orion.dig import body_place as bp
from orion.embodiment import body_place_verb

ENV = {"ORION_TURN_CORRELATION_ID": "turn-7", "ORION_DIG_HUB_URL": "http://hub.test:8080/"}
PLACE = {"place_id": "place-aa", "first_seen_at": "2026-12-27 18:05:00.1+00", "last_seen_at": "2026-12-27 19:00:00+00",
         "caption": "a wall", "looks": "82", "routes": "9", "places_all": "17"}
REFUSED = {"refusal_id": "refusal-1", "refused_at": "2026-12-29 09:00:00+00", "refusals_all": "1"}
GONE = {"forgotten_at": "2026-12-29 09:00:00+00", "looks": "4", "routes": "1", "pictures": "0", "refused": "t", "forgotten_all": "1"}


class Recorder:
    def __init__(self, answer=None, error=None):
        self.answer, self.error, self.calls = answer, error, []

    def __call__(self, url, payload, timeout):
        self.calls.append((url, payload, timeout))
        if self.error is not None:
            raise self.error
        return self.answer


def test_the_list_names_every_id_and_reads_no_embedding():
    seen = []

    def rows(sql):
        seen.append(sql)
        return [PLACE] if "FROM body_place p" in sql else [REFUSED] if "body_place_refused" in sql else [GONE]

    lines = bp.render_places(*bp.read(5, rows))
    said = "\n".join(lines)
    for words in ("place-aa  looks 82, routes 9", "first caption: a wall", "refusal-1  since 2026-12-29 09:00:00",
                  "4 looks, 1 routes, 0 pictures  (and refused)", "places your car remembers: 17, newest 1 shown", "places you refuse: 1"):
        assert words in said, words
    assert len(seen) == 3 and all("embedding" not in s and "LIMIT 5" in s for s in seen)


def test_empty_lists_read_as_zero_and_a_missing_table_as_an_error():
    assert "places you refuse: 0" in bp.render_places([], [], [])

    def broken(_):
        raise RuntimeError('relation "body_place_route" does not exist')

    with pytest.raises(bp.BodyPlaceError, match="manual_migration_body_house_map_v1.sql"):
        bp.read(5, broken)


@pytest.mark.parametrize("args", [["x"], ["0"], ["201"], ["1", "2"]])
def test_places_takes_one_small_number(args):
    with pytest.raises(bp.BodyPlaceError, match="usage"):
        bp.parse_n(args)


@pytest.mark.parametrize("args", [[], ["forget"], ["delete", "p"], ["forget", "--code", "c"], ["forget", "p", "--code"],
                                  ["forget", "p", "c"], ["forget", "p", "--yes", "c"], ["forget", "the", "hallway"]])
def test_bad_words_are_refused(args):
    with pytest.raises(bp.BodyPlaceError, match="usage"):
        bp.parse(args)


def test_the_command_and_the_verb_agree():
    assert bp.OPS == body_place_verb.OPS and bp.HTTP_TIMEOUT_SEC > body_place_verb.DO_WAIT_S
    for args in (["forget", "place-aa"], ["refuse", "place-aa", "--code", "c1"], ["unrefuse", "r1"]):
        assert body_place_verb.parse_args(bp.parse(args))[0] is not None


def test_it_posts_the_turn_and_prints_the_verbs_own_lines():
    post = Recorder({"status": "preview", "why_code": None, "lines": ["Nothing has changed yet.", "There is no undo."]})
    lines, _ = bp.act(["forget", "place-aa"], post=post, environ=ENV)
    assert post.calls == [("http://hub.test:8080/api/body/place", {"turn_id": "turn-7", "op": "forget", "target_id": "place-aa"},
                           bp.HTTP_TIMEOUT_SEC)]
    assert lines == ["body place forget: preview", "Nothing has changed yet.", "There is no undo."]
    # The Hub's own refusal has no lines, only a detail.
    lines, _ = bp.act(["forget", "p"], post=Recorder({"status": "refused", "why_code": "not_live", "detail": "no turn"}), environ=ENV)
    assert lines == ["body place forget: refused (not_live)", "no turn"]


def test_outside_a_turn_nothing_is_sent():
    post = Recorder({})
    with pytest.raises(bp.BodyPlaceError, match="only inside a turn"):
        bp.act(["forget", "p"], post=post, environ={})
    assert post.calls == []


def test_a_lost_answer_is_unknown_only_when_a_code_was_sent():
    for error in (urllib.error.URLError("reset"), urllib.error.HTTPError("http://h", 500, "x", {}, None)):
        with pytest.raises(bp.BodyPlaceError, match="may or may not have happened"):
            bp.act(["forget", "p", "--code", "c"], post=Recorder(error=error), environ=ENV)
        with pytest.raises(bp.BodyPlaceError, match="changes nothing"):
            bp.act(["forget", "p"], post=Recorder(error=error), environ=ENV)
    with pytest.raises(bp.BodyPlaceError, match="nothing was sent"):
        bp.act(["forget", "p", "--code", "c"], post=Recorder(error=urllib.error.HTTPError("http://h", 422, "x", {}, None)), environ=ENV)


def test_cli_routes_both_words(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("ORION_TURN_CORRELATION_ID", "turn-7")
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))
    post = Recorder({"status": "done", "lines": ["Done: place p is forgotten."]})
    monkeypatch.setattr(bp, "_post_json", post)
    assert dig.main(["body", "place", "forget", "p", "--code", "c1"]) == 0
    assert "Done: place p is forgotten." in capsys.readouterr().out and post.calls[0][1]["code"] == "c1"
    monkeypatch.setattr("orion.body_atlas.sources.psql_rows",
                        lambda runner, sql: [PLACE] if "FROM body_place p" in sql else [])
    assert dig.main(["body", "places", "5"]) == 0
    assert "place-aa" in capsys.readouterr().out
