"""evals/quest_rank_effect.sql rebuilds the unranked list from a fixed id order. Keep it true to core.ts."""

from __future__ import annotations

import re
from pathlib import Path

from test_sim_quest_rank import report  # noqa: F401  (module fixture: runs the real legalResults)

_SERVICE = Path(__file__).resolve().parents[1]
_SQL = (_SERVICE / "evals" / "quest_rank_effect.sql").read_text(encoding="utf-8")
_CORE = (_SERVICE / "overlay" / "convex" / "sim" / "core.ts").read_text(encoding="utf-8")


def _sql_order() -> list[str]:
    return re.findall(r"'(\w+)'", re.search(r"SELECT ARRAY\[([^\]]+)\] AS ids", _SQL)[1])


def _built(ids: list[str]) -> list[str]:
    """The query's own sort: tell_* first, then its fixed order, ties as listed."""
    order = _sql_order()
    return sorted(ids, key=lambda i: 0 if i.startswith("tell_") else order.index(i) + 1)


def test_the_query_names_every_result_the_code_can_add():
    body = _CORE[_CORE.index("export function legalResults("):]
    body = body[:body.index("\nexport ", 1)]
    added = re.findall(r"add\(\s*(?:'(\w+)'|`(tell_)\$)", body)
    assert len(added) == len(re.findall(r"\badd\(", body)), "a result id this test cannot read"
    assert [fixed for fixed, _ in added if fixed] == _sql_order()
    assert [tell for _, tell in added if tell] == ["tell_"]


def test_the_query_rebuilds_the_unranked_list(report):  # noqa: F811
    emitted, ranked = report["emitted"], report["emittedRanked"]
    seen = {i for ids in emitted.values() for i in ids}
    assert set(_sql_order()) <= seen and any(i.startswith("tell_") for i in seen)
    for purpose, ids in emitted.items():
        assert _built(ids) == ids, purpose
        assert _built(ranked[purpose]) == ids, purpose
    assert ranked["trade_news"] != emitted["trade_news"], "fixture: the quest moved nothing"
