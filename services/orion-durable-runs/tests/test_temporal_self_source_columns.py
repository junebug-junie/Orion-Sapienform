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


@pytest.mark.parametrize("query", QUERIES, ids=lambda q: q.kind)
def test_each_query_selects_every_field_its_adapter_reads(query):
    selected = set(re.findall(r"\w+", query.sql))
    missing = _fields(getattr(sources, query.kind)) - selected
    assert not missing, f"{query.kind} reads {sorted(missing)}, which its query never selects"


def test_a_concern_raised_in_chat_keeps_its_words():
    query = next(q for q in QUERIES if q.kind == "attention_loop_raised")
    assert "description" in query.sql.split("FROM attention_salience_trace")[0]
