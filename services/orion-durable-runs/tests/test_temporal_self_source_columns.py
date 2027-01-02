"""Every field a chronicle adapter reads must be in the query that feeds it.

Issue #5705: the concern adapter took its label from ``description``, its unit test handed it one, and the live query
never selected it. So 321 of 321 concerns were stored with no words.
"""
from __future__ import annotations

import inspect
import re

import pytest

from app.temporal_self_sources import QUERIES
from orion.temporal_self import sources


def _fields(adapter) -> set[str]:
    return set(re.findall(r"""\brow(?:\.get\(|\[)["'](\w+)["']""", inspect.getsource(adapter)))


def _selected(sql: str) -> set[str]:
    """The names of the query's own output columns: its outermost SELECT list, so a word in a WHERE, a string or an inner
    query does not count."""
    sql = re.sub(r"--[^\n]*|'(?:[^']|'')*'", " ", sql)
    flat, depth = [], 0                          # blank out everything in brackets, keeping the commas between columns
    for ch in sql:
        depth -= ch == ")"
        flat.append(ch if depth == 0 else " ")
        depth += ch == "("
    lists = re.search(r"\bSELECT\b(?:\s+DISTINCT\b(?:\s+ON\s*\(\s*\))?)?(.*?)\bFROM\b", "".join(flat), re.S | re.I)
    return {re.findall(r"\w+|\*", item)[-1] for item in lists.group(1).split(",") if re.search(r"\w|\*", item)}


# Older names an adapter still accepts, beside the one its query selects (project_title, project_why).
SPARE_NAMES = {"project_step": {"title", "why"}}


@pytest.mark.parametrize("query", QUERIES, ids=lambda q: q.kind)
def test_each_query_selects_every_field_its_adapter_reads(query):
    selected = _selected(query.sql)
    assert "*" not in selected
    missing = _fields(getattr(sources, query.kind)) - selected - SPARE_NAMES.get(query.kind, set())
    assert not missing, f"{query.kind} reads {sorted(missing)}, which its query never selects"


def test_a_concern_raised_in_chat_keeps_its_words():
    query = next(q for q in QUERIES if q.kind == "attention_loop_raised")
    assert {"description", "target_type", "words_in_prompt"} <= _selected(query.sql)


def test_a_wonder_sitting_made_want_requires_the_want_row():
    query = next(q for q in QUERIES if q.kind == "wonder_sitting")
    assert "orion_want_event" in query.sql
    assert "made_want" in _selected(query.sql)
    assert query.also_requires == ("orion_want_event",)


def test_a_name_only_in_a_filter_or_a_string_is_not_selected():
    assert _selected("SELECT a.x, count(y) AS n, (SELECT z FROM u) AS w FROM t WHERE label = 'title' AND kind = 1") == {
        "x", "n", "w"}
