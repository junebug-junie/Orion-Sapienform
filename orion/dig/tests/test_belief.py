"""`dig belief`. Every sentence is invented."""
from __future__ import annotations

import pytest

from orion.dig import __main__ as dig
from orion.dig import belief as B
from orion.dig.tests.test_dig import run  # noqa: F401 -- the shared way to call the command

ENV = {B.TURN_ID_ENV: "turn-1", B.HUB_URL_ENV: "http://hub"}


class Hub:
    def __init__(self, **answers):
        self.answers = {"begin": (200, {"property": "claim", "node_id": "it's", "words": "Tea cools fast", "run_id": "aaaaaa"}),
                        "done": (200, {"change_id": "mc_1"}), "why": (200, {"change_id": "mc_1"}), **answers}
        self.asked = []

    def __call__(self, url, body):
        step = url.rsplit("/", 1)[1]
        self.asked.append((step, dict(body)))
        return self.answers[step]


def test_the_old_words_are_read_before_the_graph_is_written_and_the_reason_goes_with_it():
    hub, wrote = Hub(), []

    def graph(cypher):
        assert [s for s, _ in hub.asked] == ["begin"]
        wrote.append(cypher)
        return 1

    lines, full = B.change("prior:it's", "Tea \\ isn't fast", "I timed it", post=hub, environ=ENV, graph=graph)
    assert wrote == ["MATCH (n:Prior) WHERE toString(coalesce(n.prior_id, n.id)) = 'it\\'s' "
                     "SET n.claim = 'Tea \\\\ isn\\'t fast', n.last_run_id = 'aaaaaa' RETURN count(n) AS changed"]
    assert hub.asked[1] == ("done", {"turn_id": "turn-1", "target": "prior:it's", "reason": "I timed it"})
    assert "Before: Tea cools fast" in lines and "Why: I timed it" in lines and full["change_id"] == "mc_1"


def test_a_change_needs_no_reason():
    lines, _ = B.change("prior:a", "x", None, post=Hub(), environ=ENV, graph=lambda c: 1)
    assert "Why: no reason given" in lines


@pytest.mark.parametrize("status, detail", [(409, "keeping changes of mind is switched off"), (0, "could not reach Hub (URLError)")])
def test_when_hub_cannot_keep_the_old_words_nothing_is_written_and_orion_is_told_they_still_can(status, detail):
    with pytest.raises(B.BeliefError, match="nothing was changed.*directly, as before"):
        B.change("prior:a", "x", None, post=Hub(begin=(status, {"detail": detail})), environ=ENV, graph=lambda c: pytest.fail("wrote"))


def test_a_record_that_fails_after_the_write_is_said():
    lines, _ = B.change("prior:a", "x", "y", post=Hub(done=(503, {"detail": "away"})), environ=ENV, graph=lambda c: 1)
    assert lines[0] == "prior:a is changed in your graph." and "without your reason" in lines[1]


def test_a_write_with_a_lost_answer_is_not_called_failed():
    def lost(cypher):
        raise TimeoutError

    with pytest.raises(B.BeliefError, match="may or may not be in it"):
        B.change("prior:a", "x", None, post=Hub(), environ=ENV, graph=lost)


def test_outside_a_turn_or_with_a_wrong_form_nothing_happens():
    for args in (["change", "prior:a"], ["change", "belief:a", "x"], ["why", "mc_1"], ["because"], ["change", "prior:a", "x", "--because"]):
        with pytest.raises(dig.DigError, match="usage: belief"):
            dig.cmd_belief(args, None, post=Hub(), environ=ENV, graph=lambda c: 1)
    with pytest.raises(B.BeliefError, match="inside one of your turns"):
        B.change("prior:a", "x", None, post=Hub(), environ={}, graph=lambda c: pytest.fail("wrote"))


def test_the_list_says_who_when_and_why_and_puts_a_later_reason_with_its_change():
    base = {"node_key": "prior:a", "old_words": "old", "new_words": "new", "created_at": "2027-01-05 12:00:00+00", "event_ids": "{}", "run_id": ""}
    lines = B.list_lines([{**base, "change_id": "mr_1", "kind": "reason_added", "made_by": "orion_dig", "reason": "I saw it", "event_ids": "{mind_change:mc_1,correlation:t}"},
                          {**base, "change_id": "mc_1", "kind": "words", "made_by": "unknown", "reason": ""},
                          {**base, "change_id": "mc_0", "kind": "words", "made_by": "run", "run_id": "aaaaaa", "reason": ""}])
    text = "\n".join(lines)
    assert "by an unknown hand  (mc_1)" in text and "I saw it" in text and "by run aaaaaa" in text and "no reason given" in text
    assert B.list_lines([]) == ["No change of mind is kept yet."]


def test_the_write_asks_the_graph_for_the_safe_reply_format(monkeypatch):
    """A plain reply can crash the live server when a list is in it (issue #5896)."""
    import redis

    from orion.graph.compact_reply import compact_reply

    asked = []

    class Graph:
        def __init__(self, **_): ...
        def close(self): ...
        def execute_command(self, *args):
            asked.append(args)
            return compact_reply(["changed"], [[2]])

    monkeypatch.setattr(redis, "Redis", Graph)
    login = {f"ORION_CURIOSITY_GRAPH_{k}": v for k, v in dict(HOST="h", PORT="1", USER="u", PASSWORD="made-up", OWN="g").items()}
    assert B._own_graph(login)("MATCH (n) RETURN count(n) AS changed") == 2
    assert asked == [("GRAPH.QUERY", "g", "MATCH (n) RETURN count(n) AS changed", "--compact")]


@pytest.mark.parametrize("rows, said", [
    (None, "could not be read just now"), ([{"read_at": "", "n": "0", "old": ""}], "has not been compared yet"),
    ([{"read_at": "2027-01-05 12:00:00+00", "n": "9", "old": "f"}], "All 9 .* last read at 2027-01-05 12:00 UTC. What is not listed here was the same"),
    ([{"read_at": "2027-01-05 12:00:00+00", "n": "9", "old": "t"}], "over 2 hours ago")])
def test_no_change_and_not_looked_are_two_things(rows, said):
    import re

    assert re.search(said, B.read_line(rows))


def test_the_list_starts_with_when_the_graph_was_read(tmp_path, monkeypatch):
    monkeypatch.setenv("ORION_DIG_HOME", str(tmp_path))

    class Psql:
        def run_csv(self, sql, _):
            return ("read_at,n,old\n2027-01-05 12:00:00+00,9,f\n", "", 0) if sql == B.READ_SQL else ("change_id\n", "", 0)

    text = dig.cmd_belief([], dig.Out("t"), runner=Psql())
    assert text.startswith("All 9 of your") and "No change of mind is kept yet." in text


def test_nodes_without_an_id_are_counted_with_orions_own_login():
    asked = []
    line = B.without_id_line({}, lambda cypher: asked.append(cypher) or 12)
    assert line.startswith("12 of your") and all(f"n:{label} " in asked[0] for label in ("Prior", "Finding", "Concept")) and " SET " not in asked[0]
    assert B.without_id_line({}, lambda _: 0) is None and "could not be read" in B.without_id_line({})
