"""Reads that must never ask FalkorDB to print a list (issue #5896)."""
import os
import uuid

import pytest

from orion.graph.compact_reply import compact_reply, read_rows, rows_from_reply

LISTS = ["dream 2026-09-02, 'Lines'", "my.metric reading 3,2 twice"]


class _Client:
    def __init__(self, reply):
        self.reply, self.sent = reply, []

    def execute_command(self, *args):
        self.sent.append(args)
        return self.reply


def test_every_read_asks_for_the_compact_format():
    client = _Client(compact_reply(["evidence"], [[LISTS]]))
    assert read_rows(client, "g", "MATCH (a) RETURN a.evidence AS evidence") == [{"evidence": LISTS}]
    assert client.sent == [("GRAPH.RO_QUERY", "g", "MATCH (a) RETURN a.evidence AS evidence", "--compact")]


def test_single_values_stay_as_the_plain_format_sent_them():
    """The readers that moved here already turn '1.5' and 'true' into numbers and booleans."""
    row = rows_from_reply(compact_reply(["i", "f", "b", "n", "s"], [[3, 1.5, True, None, "[not a list]"]]))[0]
    assert row == {"i": 3, "f": "1.5", "b": "true", "n": None, "s": "[not a list]"}


def test_a_list_keeps_commas_and_nests():
    value = [LISTS[0], [1, None], {"k": ["a, b"]}]
    assert rows_from_reply(compact_reply(["v"], [[value]])) == [{"v": [LISTS[0], [1, None], {"k": ["a, b"]}]}]


def test_dates_read_as_the_plain_format_wrote_them():
    # Wire values read from FalkorDB 4.18.11 for localdatetime, date and localtime.
    reply = [[[1, "at"], [1, "day"], [1, "hour"]], [[[13, 1798160523], [14, 1798156800], [15, -2208985077]]], []]
    assert rows_from_reply(reply) == [{"at": "2026-12-25T01:02:03", "day": "2026-12-25", "hour": "01:02:03"}]


def test_a_duration_reads_as_text_and_an_unknown_type_is_refused():
    assert rows_from_reply([[[1, "d"]], [[[16, 93600]]], []]) == [{"d": "PT93600S"}]
    with pytest.raises(ValueError, match="column d: unknown FalkorDB value type 99"):
        rows_from_reply([[[1, "d"]], [[[99, 1]]], []])


@pytest.mark.parametrize("reply", [None, [], [["only stats"]], ["only-stats"], [["h"], None, []], "not a list", 7])
def test_no_answer_is_an_error_and_zero_rows_is_an_empty_list(reply):
    with pytest.raises(ValueError, match="no rows part"):
        rows_from_reply(reply)
    assert rows_from_reply(compact_reply(["x"], [])) == []


def test_a_reader_reports_no_answer_as_the_graph_being_unavailable():
    from orion.curiosity.worldview import WorldviewReader, WorldviewUnavailable

    reader = WorldviewReader(host="x", port=1, graph_name="g", client=_Client([["only stats"]]))
    with pytest.raises(WorldviewUnavailable, match="no rows part"):
        reader.query("MATCH (a) RETURN a.x AS x")


def test_a_plain_reply_is_refused_not_misread():
    with pytest.raises(ValueError, match="column claim"):
        rows_from_reply([["claim"], [["a"]], []])


def test_a_whole_node_is_refused_by_name():
    with pytest.raises(ValueError, match="column n is a node"):
        rows_from_reply([[[1, "n"]], [[[8, [0, [0], []]]]], []])


@pytest.mark.skipif(not os.getenv("ORION_TEST_FALKOR_URI"), reason="needs a throwaway FalkorDB")
def test_real_falkor_plain_and_compact_agree_except_for_lists():
    import redis

    client, graph = redis.Redis.from_url(os.environ["ORION_TEST_FALKOR_URI"], decode_responses=True), f"t_{uuid.uuid4().hex}"
    cypher = ("MATCH (a:A) RETURN a.i AS i, a.f AS f, a.b AS b, a.none AS none, a.s AS s, localdatetime('2026-12-25T01:02:03') AS at, "
              "a.e AS e, [] AS empty, {k: a.e} AS m, labels(a) AS labels")
    try:
        client.execute_command("GRAPH.QUERY", graph, "CREATE (:A {i: 3, f: 0.55, b: true, s: 'x', e: ['a, b', 'c']})")
        plain = client.execute_command("GRAPH.RO_QUERY", graph, cypher)  # short on purpose: far from any buffer end
        row = read_rows(client, graph, cypher)[0]
        singles = ("i", "f", "b", "none", "s", "at")
        assert {k: row[k] for k in singles} == {k: v for k, v in zip(plain[0], plain[1][0]) if k in singles}
        assert (row["e"], row["empty"], row["m"], row["labels"]) == (["a, b", "c"], [], {"k": ["a, b", "c"]}, ["A"])
        with pytest.raises(ValueError, match="is a node"):
            read_rows(client, graph, "MATCH (a:A) RETURN a")
    finally:
        client.execute_command("GRAPH.DELETE", graph)
        client.close()
