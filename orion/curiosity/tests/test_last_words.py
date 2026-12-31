"""Last known words (orion/curiosity/last_words.py) and what is said of a change. Every sentence here is invented."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from orion.curiosity import last_words as L
from orion.curiosity.mind_change import change_text
from orion.curiosity.worldview import WorldviewUnavailable

T0 = datetime(2027, 1, 5, 12, 0, tzinfo=timezone.utc)


def minutes(n: float) -> datetime:
    return T0 + timedelta(minutes=n)


class Reader:
    def __init__(self, broken=(), **labels):
        self.rows, self.broken = labels, broken

    def query(self, cypher):
        label = cypher.split("(n:")[1].split(")")[0]
        if label in self.broken:
            raise WorldviewUnavailable("away")
        return self.rows.get(label, [])


def node(**props) -> L.NodeNow:
    label = props.pop("label", "Prior")
    return L.read_nodes(Reader(**{label: [props]})).popitem()[1]


def stored(n: L.NodeNow, seen_at=T0) -> dict:
    return {**L.last_row(n, None), "seen_at": seen_at, "gone_at": None}


def test_each_kind_reads_its_own_sentence_and_a_node_with_no_id_is_not_read():
    nodes = L.read_nodes(Reader(Prior=[{"prior_id": "tea", "claim": "Tea cools fast", "confidence": "0.4", "times_tested": 2}, {"claim": "nobody's"}],
                                Finding=[{"id": "f1", "text": "It took nine minutes"}], Concept=[{"concept_id": "c:1", "note": ["warm", "slow"]}]))
    assert {k: n.words() for k, n in nodes.items()} == {
        "prior:tea": ("Tea cools fast", "claim"), "finding:f1": ("It took nine minutes", "text"), "concept:c:1": ("warm; slow", "note")}
    assert nodes["prior:tea"].confidence == 0.4 and nodes["finding:f1"].times_tested is None and L.label_of("concept:c:1") == "Concept"


def test_a_failed_or_a_cut_read_is_no_read(monkeypatch):
    rows = [{"prior_id": "a", "claim": "x"}, {"prior_id": "b", "claim": "y"}]
    assert L.read_nodes(Reader(Prior=rows, broken=("Concept",))) is None
    monkeypatch.setattr(L, "READ_LIMIT", 2)
    assert L.read_nodes(Reader(Prior=rows)) is None


@pytest.mark.parametrize("change, kind", [
    ({"confidence": 0.9, "times_tested": 4}, None),
    ({"claim": "Tea  cools\nfast"}, None),
    ({"status": "supported"}, None),
    ({"statement": "said another way too"}, None),       # a second property beside the one that stands
    ({"claim": None}, None),                               # a sentence that went away is not a new one
    ({"claim": "Tea stays hot"}, "words"),
    ({"status": "refuted"}, "closed"),
    ({"status": "retired_unresolvable", "claim": "Nobody can tell"}, "closed"),
])
def test_what_is_a_change_and_what_is_not(change, kind):
    before = {"prior_id": "tea", "claim": "Tea cools fast", "status": "open", "confidence": 0.4}
    old = stored(node(**before))
    row = L.last_row(node(**{**before, **change}), old)
    found = L.change_between(old, row)
    assert (found.kind if found else None) == kind
    assert row["words"], "the last words are kept, also when the node lost them"
    if found:
        assert found.old_words == "Tea cools fast"


def test_opened_again_is_a_change():
    old = stored(node(prior_id="tea", claim="Tea cools fast", status="refuted"))
    assert L.change_between(old, L.last_row(node(prior_id="tea", claim="Tea cools fast", status="open"), old)).kind == "reopened"


def test_one_id_on_two_nodes_always_gives_the_same_copy():
    rows = [{"prior_id": "tea", "claim": "older", "times_tested": 3, "graph_id": 1}, {"prior_id": "tea", "claim": "fork", "times_tested": 0, "graph_id": 2}]
    assert {L.read_nodes(Reader(Prior=r))["prior:tea"].words()[0] for r in (rows, rows[::-1])} == {"older"}


def behind(turns, *, watching=minutes(-60), **ids):
    old = stored(node(prior_id="tea", claim="x", run_id="maker"))
    return L.run_behind(node(prior_id="tea", claim="y", run_id="maker", **ids), old, turns, between_from=T0, between_to=minutes(10), watching_since=watching)


def test_a_run_is_named_when_the_node_carries_its_id_or_nothing_else_was_open():
    a, b = L.Turn("ta", "aaaaaa", minutes(-1)), L.Turn("tb", "bbbbbb", minutes(5), minutes(8))
    chat = L.Turn("tc", None, minutes(2), minutes(3))
    assert behind([a]) == "aaaaaa"
    assert behind([a, b]) is None and behind([a, chat]) is None
    assert behind([a, b], last_run_id="bbbbbb") == "bbbbbb"
    assert behind([], last_run_id="cccccc") == "cccccc"                              # stamped since the last read
    assert behind([]) is None
    over = L.Turn("tm", "maker", minutes(-9), minutes(0.05))                             # it ended just after the last read, its stamp stays
    assert behind([over, chat]) is None and behind([over]) is None
    assert behind([L.Turn("ta", "aaaaaa", minutes(1))]) is None                        # part of the time nobody was there
    assert behind([L.Turn("ta", "aaaaaa", minutes(-1), minutes(9))]) is None
    assert behind([a], watching=minutes(1)) is None                                    # Hub had just started: nobody kept a list
    assert behind([a, L.Turn("old", "dddddd", minutes(-9), minutes(-5))]) == "aaaaaa"  # over before


def row(**kw) -> dict:
    return {"change_id": "mc_1", "node_key": "prior:tea", "kind": "words", "old_words": "Tea cools fast", "new_words": "Tea cools slowly", "new_status": "open",
            "made_by": "run", "between_from": T0, "between_to": minutes(30), "reason": None, "created_at": minutes(30), **kw}


def test_a_change_in_words():
    assert change_text(row(), who="You") == 'You changed a belief. Before: "Tea cools fast" Now: "Tea cools slowly" Why: no reason given'
    assert change_text(row(kind="closed", new_status="refuted", new_words="Tea cools fast", reason="I timed it")) == (
        'Closed a belief as proved wrong. It says: "Tea cools fast" Why: I timed it')
    unknown = change_text(row(made_by="unknown", node_key="finding:f"), who="You")
    assert unknown.startswith("A finding changed, by an unknown hand, between 2027-01-05 05:00 and 2027-01-05 05:30.") and "You" not in unknown


def test_a_label_near_the_limit_warns_and_a_node_without_an_id_is_counted(monkeypatch, caplog):
    caplog.set_level("INFO")
    monkeypatch.setattr(L, "READ_LIMIT", 10)
    nodes = L.read_nodes(Reader(Prior=[{"prior_id": f"p{i}", "claim": "x"} for i in range(8)], Finding=[{"text": "no id"}], Concept=[]))
    assert len(nodes) == 8 and "last_words_read_near_limit label=Prior rows=8" in caplog.text and "last_words_without_id label=Finding nodes=1" in caplog.text


@pytest.mark.parametrize("kind, who, said", [("gone", "run", "Took a finding out of the graph. It said:"), ("gone", "unknown", "A finding left the graph, by an unknown hand, between"),
                                             ("returned", "run", "Put a finding back. It says:"), ("returned", "unknown", "A finding came back, by an unknown hand")])
def test_leaving_and_coming_back_are_told_in_words(kind, who, said):
    from datetime import datetime, timezone

    from orion.curiosity.mind_change import change_text

    at = datetime(2027, 1, 5, tzinfo=timezone.utc)
    assert said in change_text({"kind": kind, "node_key": "finding:f", "made_by": who, "new_status": None, "between_from": at, "between_to": at,
                                "old_words": "Nine", "new_words": None if kind == "gone" else "Nine", "reason": None})
